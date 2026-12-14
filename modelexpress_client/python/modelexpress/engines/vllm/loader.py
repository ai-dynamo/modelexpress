# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
ModelExpress Custom Model Loader for vLLM.

This loader hooks into vLLM's weight loading pipeline to perform RDMA transfers
of fully-processed model tensors. Registration happens AFTER
process_weights_after_loading() so that all final tensors are captured.
Tensor discovery uses named_parameters() and named_buffers(); bare tensor
attributes created during post-processing (e.g. FP8 scales, MLA projections)
are auto-promoted to non-persistent buffers via capture_tensor_attrs().

Uses LoadStrategyChain to auto-detect the best loading strategy:
    1. RDMA (P2P GPU transfer via NIXL) - if a source is already serving
    2. ServerCache (stream weights from ModelExpress Server) - set MODEL_EXPRESS_NO_SHARED_STORAGE=1
    3. InstantTensor (fast local safetensors, direct I/O + GDS) - set MX_INSTANT_TENSOR=0 to disable
    4. ModelStreamer (S3/GCS/Azure/local via runai-model-streamer) - set MX_MODEL_URI
    5. GDS (GPUDirect Storage) - direct file-to-GPU, bypassing CPU
    6. Default (vLLM DefaultModelLoader) - standard CPU-staged loading

Usage:
    --load-format modelexpress
    --load-format mx  (backward-compatible alias)
"""

from __future__ import annotations

import logging
import time

import torch
import torch.nn as nn

from ... import configure_vllm_logging, envs, model_prefetch, p2p_pb2
from ...load_strategy import (
    LoadContext,
    drain_tensor_readers,
    publish_metadata,
    register_tensors,
    run_load_strategy_chain,
    validate_load_strategy_chain,
    unpublish_metadata,
)
from ...load_strategy.context import versioned_source_identity
from ...metrics import enable_metrics, metrics
from ...nixl_transfer import NixlTransferManager
from ...tensor_utils import adopt_bare_tensors
from ...vmm.runtime import log_arena_post_load, maybe_enter_vmm_arena
from .adapter import (
    _native_load_config,
    build_vllm_load_context,
    cold_start_expected_workers,
    cold_start_load_config,
    validate_cold_start_format,
)
from .artifacts import (
    _vllm_health_ready,
    install_vllm_cache_artifacts,
    schedule_vllm_cache_artifact_publish,
)
from .source_identity import (
    _is_speculative_draft,
    is_pinned_revision,
    speculative_target_config,
)

from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.utils import initialize_model
from vllm.utils.torch_utils import set_default_torch_dtype

logger = logging.getLogger(__name__)


_loader_registry: dict[tuple[int, str], MxModelLoader] = {}
# Set once the sleep-hook guard has explained itself in this process.
_sleep_hook_guard_warned = False


def _sleep_hook_gap(load_format) -> str | None:
    """Why vLLM's worker will not call this loader's sleep hooks, or None if it will.

    vllm-project/vllm#57011 added `on_sleep`/`on_wake_up`/`reload_model` to
    vLLM's own BaseModelLoader and made `Worker.sleep()`/`wake_up()` call them
    on the loader bound to the model. Before it, MX's overrides are dead code.
    Probed by capability rather than version so nightlies and backports count.

    Binding happens in BaseModelLoader.load_model or in vLLM's in-tree
    ModelExpressModelLoader wrapper, which also forwards the hooks to MX.
    MxModelLoader overrides load_model and does not bind itself, so a load
    format MX registered as a plugin (mapped straight to MxModelLoader) never
    gets the hooks called, even on a vLLM that has them.
    """
    if "on_sleep" not in vars(BaseModelLoader):
        return (
            "the installed vLLM does not call model loader sleep hooks "
            "(needs a vLLM release containing vllm-project/vllm#57011)"
        )
    import vllm.model_executor.model_loader as model_loader

    registry = getattr(model_loader, "_LOAD_FORMAT_TO_MODEL_LOADER", None)
    registered = registry.get(load_format) if isinstance(registry, dict) else None
    if (
        not isinstance(registered, type)
        or issubclass(registered, MxModelLoader)
        or "on_sleep" not in vars(registered)
    ):
        return (
            f"load format {load_format!r} is not served by vLLM's in-tree "
            "ModelExpress loader, the only path that forwards sleep hooks to MX "
            "(use --load-format modelexpress)"
        )
    return None


def _guard_sleep_without_hooks(load_config, model_config, ctx: LoadContext) -> None:
    """Keep a sleep-mode engine from serving as a P2P source when vLLM won't
    tell MX it is going to sleep.

    Without on_sleep() the publication stays READY while sleep() unmaps the
    registered weights, and a peer reading them crashes. Receiving weights is
    unaffected: only publication is withheld.
    """
    global _sleep_hook_guard_warned
    # `is True`: vLLM's flag is a bool; a mocked config must not trip this.
    if getattr(model_config, "enable_sleep_mode", False) is not True:
        return
    gap = _sleep_hook_gap(getattr(load_config, "load_format", None))
    if gap is None:
        return
    ctx.serve_p2p_source = False
    if not _sleep_hook_guard_warned:
        _sleep_hook_guard_warned = True
        logger.warning(
            f"[Worker {ctx.global_rank}] vLLM sleep mode is enabled but {gap}. "
            "A sleeping source would stay published while its GPU weights are "
            "unmapped, crashing peers that read it, so this engine will NOT "
            "serve as a ModelExpress P2P source; it can still load weights from "
            "peers. To serve, upgrade vLLM to a release containing "
            "vllm-project/vllm#57011 and load with --load-format modelexpress, "
            "or disable sleep mode."
        )


def get_model_loader(device_id: int, role: str = "main") -> MxModelLoader | None:
    """Return the loader for a completed model session on this device."""
    return _loader_registry.get((device_id, role))


class MxModelLoader(BaseModelLoader):
    """
    Auto-detecting model loader for ModelExpress.

    Uses LoadStrategyChain to find the best available loading strategy
    (RDMA P2P, GDS, or default disk loading), then registers tensors
    with NIXL and publishes metadata so future nodes can discover this
    one as a source.
    """

    def __init__(self, load_config: LoadConfig):
        super().__init__(_native_load_config(load_config))
        configure_vllm_logging()
        # Unconditionally, and off the load path: a run that skips P2P and falls
        # back to a local or HuggingFace path must still bring the exporter up,
        # or it produces output byte-identical to MX_METRICS_ENABLED=0 -- the run
        # you most need to diagnose. No-op unless enabled; never raises.
        enable_metrics()
        self._ctx: LoadContext | None = None
        # Set by on_sleep(), consulted by on_wake_up(): wake_up(tags) doesn't
        # carry the preceding sleep's level, so this loader remembers it.
        self._last_sleep_level: int | None = None

    def load_model(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str = "",
    ) -> nn.Module:
        """Load model, auto-detecting the best loading strategy.

        `prefix` is vLLM's BaseModelLoader.load_model argument for initializing
        a model subtree. ModelExpress does not interpret it; it is passed through
        to vLLM's initialize_model().
        """
        return self._load_or_reload_model(vllm_config, model_config, prefix)

    def reload_model(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        model: nn.Module,
        prefix: str = "",
        restore: bool = False,
        *,
        is_checkpoint_format: bool = True,
    ) -> nn.Module:
        """Reload weights into an already-initialized model.

        Unlike `load_model`, `model` is required: the strategy chain runs
        against this existing instance instead of building a fresh one via
        `initialize_model()`. Each strategy decides what a reload changes for
        it: those that stream weights through vLLM's load_weights() run inside
        vLLM's selected reload mode (direct or layerwise), while RDMA writes
        processed weights into the existing buffers without entering that mode.

        Peers must not read weights while they are being overwritten, so P2P
        source-serving stops first unless a prior sleep() already stopped it.
        The strategy chain registers and republishes the reloaded tensors.

        `restore=True` says `model` holds `model_config`'s weights from another
        loader, for example before a process checkpoint, so RDMA may refill them.
        It enables P2P without requiring it: RDMA needs a revision that pins the
        captured checkpoint (MX_MODEL_REVISION or a full commit hash), a peer
        catalog naming every target tensor and a reachable peer; otherwise the
        reload comes from storage. After a level-2 sleep, map the weight storage
        back before calling.
        """
        if not is_checkpoint_format:
            raise ValueError(
                "MxModelLoader.reload_model does not support is_checkpoint_format=False"
            )
        if envs.MX_P2P_COLD_START:
            raise RuntimeError("MX cold start does not support model reload")
        if self._last_sleep_level is None:
            self._stop_serving()
        return self._load_or_reload_model(
            vllm_config, model_config, prefix, model, restore
        )

    def _load_or_reload_model(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str = "",
        model: nn.Module | None = None,
        restore: bool = False,
    ) -> nn.Module:
        """Load model, auto-detecting the best loading strategy.

        `prefix` is vLLM's BaseModelLoader.load_model argument for initializing
        a model subtree. ModelExpress does not interpret it; it is passed through
        to vLLM's initialize_model().
        """
        load_start = time.perf_counter()

        is_speculative_draft = _is_speculative_draft(vllm_config, model_config)
        self._validate_load_policy(is_speculative_draft=is_speculative_draft)

        ctx = build_vllm_load_context(vllm_config, model_config)
        ctx.is_reload = model is not None
        if is_speculative_draft:
            # vLLM delivers both sessions' sleep hooks through the main loader.
            main = get_model_loader(ctx.device_id)
            if main is not None:
                ctx.serve_p2p_source = main._ctx.serve_p2p_source
            elif (
                getattr(speculative_target_config(vllm_config), "enable_sleep_mode", False) is True
                or getattr(model_config, "enable_sleep_mode", False) is True
            ):
                ctx.serve_p2p_source = False
        else:
            _guard_sleep_without_hooks(self.load_config, model_config, ctx)
        if ctx.is_reload and self._ctx is not None:
            # Snapshot: a refit rewrites the live identity's revision in place.
            ctx.loaded_identity = p2p_pb2.SourceIdentity()
            ctx.loaded_identity.CopyFrom(self._ctx.identity)
        elif ctx.is_reload and restore and not is_pinned_revision(vllm_config, model_config):
            logger.info(
                f"[Worker {ctx.global_rank}] Restore needs a revision that pins "
                f"the checkpoint, not {ctx.identity.revision!r}; skipping RDMA"
            )
        elif ctx.is_reload and restore:
            ctx.loaded_identity = p2p_pb2.SourceIdentity()
            ctx.loaded_identity.CopyFrom(ctx.identity)
            ctx.require_exact_tensor_catalog = True
            adopt_bare_tensors(model, ctx.accelerator_backend)
        if envs.MX_ARTIFACT_READY_URL.strip():
            ctx.source_ready_fn = lambda: _vllm_health_ready(ctx)

        logger.info(
            f"[Worker {ctx.global_rank}] MxModelLoader starting "
            f"(model={ctx.identity.model_name}, p2p_enabled={ctx.p2p_enabled}, "
            f"p2p_role={ctx.p2p_role})"
        )
        try:
            model = self._load_model(
                vllm_config, model_config, prefix, ctx, model
            )
        except BaseException:
            if ctx.donor_lease is not None:
                ctx.donor_lease.stop()
            if is_speculative_draft and envs.MX_P2P_COLD_START:
                # A fatal draft load aborts worker startup before the donor is healthy.
                main = get_model_loader(ctx.device_id)
                if main is not None and main._ctx.donor_lease is not None:
                    main._ctx.donor_lease.stop()
            raise

        if ctx.p2p_enabled:
            self._ctx = ctx
            _loader_registry[ctx.device_id, ctx.p2p_role] = self

        total_time = time.perf_counter() - load_start
        logger.info(
            f"[Worker {ctx.global_rank}] MxModelLoader.load_model() COMPLETE "
            f"in {total_time:.2f}s"
        )
        return model.eval()

    def _load_model(
        self,
        vllm_config: VllmConfig,
        model_config: ModelConfig,
        prefix: str,
        ctx: LoadContext,
        model: nn.Module | None = None,
    ) -> nn.Module:
        # L0 wraps everything below, and the four L1 phases inside it are
        # disjoint, so their sum is bounded by the total by construction. The
        # timers only bracket existing calls; nothing here changes load order.
        model_id = ctx.identity.model_name
        with metrics.time_load("vllm", model_id, ctx.p2p_role):
            # vLLM sleep mode loads inside its own memory pool, where torch
            # before 2.13 cannot destroy the arena's pool on exit.
            release_idle = True
            if getattr(model_config, "enable_sleep_mode", False):
                from ...vmm import hook as vmm_hook

                release_idle = vmm_hook.pool_release_safe_in_pool_scope()
            with maybe_enter_vmm_arena(ctx, release_idle=release_idle):
                if ctx.p2p_enabled and ctx.p2p_role == "main":
                    with metrics.time_load_phase("vllm", model_id, "artifact_install"):
                        install_vllm_cache_artifacts(ctx)
                with set_default_torch_dtype(model_config.dtype):
                    with ctx.target_device:
                        if model is None:
                            with metrics.time_load_phase(
                                "vllm", model_id, "model_init"
                            ):
                                model = initialize_model(
                                    vllm_config=vllm_config,
                                    model_config=model_config,
                                    prefix=prefix,
                                )

                    if (
                        envs.MX_P2P_COLD_START
                        and ctx.p2p_role == "main"
                        and ctx.serve_p2p_source
                    ):
                        # A replica that will not publish must not take the
                        # donor lease that others wait on for its source.
                        from ...cold_start import coordinate

                        coordinate(ctx, cold_start_expected_workers(vllm_config))

                    with metrics.time_load_phase("vllm", model_id, "chain"):
                        model = self._run_load_strategy_chain(model, ctx)

                    if ctx.p2p_enabled and ctx.p2p_role == "main":
                        # Scheduling the publish, not completing it: the work is
                        # handed to a background thread, so this phase measures
                        # the handoff and never the upload.
                        with metrics.time_load_phase("vllm", model_id, "publish"):
                            # NIXL artifacts are served by the worker gRPC
                            # server, which only a P2P source starts.
                            if (
                                ctx.serve_p2p_source
                                or envs.MX_ARTIFACT_BACKEND.strip().lower() != "nixl"
                            ):
                                schedule_vllm_cache_artifact_publish(ctx)

            log_arena_post_load(ctx)

        return model

    def _validate_load_policy(self, *, is_speculative_draft: bool = False) -> None:
        validate_load_strategy_chain()
        # Up front, so a bad value fails at startup even when P2P or the streamer would load.
        validate_cold_start_format()

    def _run_load_strategy_chain(self, model: nn.Module, ctx: LoadContext) -> nn.Module:
        return run_load_strategy_chain(model, ctx)

    def download_model(self, model_config: ModelConfig) -> None:
        """Download the model so it can be loaded immediately."""
        self._validate_load_policy()

        if model_prefetch.is_enabled():
            # Without shared storage this would pull the full weight set from
            # Hugging Face before any strategy runs, defeating P2P-first and
            # failing outright when the worker is offline. The strategy chain
            # decides where the weights come from.
            logger.info(
                "MODEL_EXPRESS_NO_SHARED_STORAGE is set; leaving weight "
                "acquisition to the ModelExpress strategy chain"
            )
            return

        disk_config = cold_start_load_config(self.load_config)
        DefaultModelLoader(disk_config).download_model(model_config)

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        """Load weights into an already-initialized model (standalone API)."""
        disk_config = cold_start_load_config(self.load_config)
        DefaultModelLoader(disk_config).load_weights(model, model_config)

    def _worker_loaders(self):
        """vLLM delivers worker-wide lifecycle hooks to the main loader."""
        yield self
        if self._ctx is not None and self._ctx.p2p_role == "main":
            draft = get_model_loader(self._ctx.device_id, "draft")
            if draft is not None and draft is not self:
                yield draft

    def on_sleep(self, level: int) -> None:
        """Stop P2P source-serving before vLLM's sleep() invalidates the GPU
        memory this loader registered with NIXL.

        Applies regardless of level: both level 1 (offload) and level 2
        (discard) unmap the physical GPU pages backing the registered
        virtual addresses, so a peer's RDMA read against either would hit
        invalid memory.
        """
        if envs.MX_P2P_COLD_START:
            raise RuntimeError("MX cold start does not support sleep/wake")
        for loader in self._worker_loaders():
            loader._last_sleep_level = level
            loader._stop_serving()

    def on_wake_up(self, tags: list[str] | None) -> None:
        """Resume P2P source-serving once vLLM's wake_up() has restored
        valid GPU memory.

        Only for level 1: wake_up() restores offloaded weights to GPU. For
        level 2, weights are discarded with no backup -- content is only
        valid again once reload_weights() actually repopulates them, and
        reload_model() registers and republishes the replica itself.
        wake_up() doesn't carry the sleep level itself, so this reads it back
        from what on_sleep() recorded, and clears it once weights are awake.
        """
        wake_weights = tags is None or "weights" in tags
        if not wake_weights:
            return

        for loader in self._worker_loaders():
            loader._wake_weights()

    def _wake_weights(self) -> None:
        last_sleep_level = self._last_sleep_level
        self._last_sleep_level = None
        if self._ctx is None or last_sleep_level != 1:
            return

        if self._ctx.nixl_manager is None:
            register_tensors(None, self._ctx, reuse_discovered=True)
        publish_metadata(self._ctx)

    def _stop_serving(self) -> None:
        """Withdraw the publication and release the NIXL agent, if serving."""
        if self._ctx is None:
            return

        unpublish_metadata(self._ctx)
        if self._ctx.donor_lease is not None:
            self._ctx.donor_lease.stop()
            self._ctx.donor_lease = None
        if self._ctx.nixl_manager is not None:
            self._ctx.nixl_manager.shutdown()
            self._ctx.nixl_manager = None

    @property
    def nixl_manager(self) -> NixlTransferManager | None:
        """Access the NIXL manager for external use."""
        if self._ctx is not None:
            return self._ctx.nixl_manager
        return None

    @property
    def tensors(self) -> dict[str, torch.Tensor]:
        """Access the registered tensor dict."""
        if self._ctx is not None:
            return self._ctx.tensors
        return {}

    @property
    def worker_id(self) -> str | None:
        """Return the inference P2P worker ID for this model session."""
        if self._ctx is not None:
            return self._ctx.worker_id
        return None

    def unpublish_runtime_tensors(self) -> None:
        """Withdraw the worker's versioned publications before an active refit."""
        withdrawn = []
        try:
            for loader in self._worker_loaders():
                ctx = loader._ctx
                if ctx is not None:
                    drain_tensor_readers(ctx, timeout=envs.MX_TRANSFER_TIMEOUT)
                    unpublish_metadata(ctx)
                    withdrawn.append(ctx)
        except BaseException:
            for ctx in withdrawn:
                publish_metadata(ctx)
            raise

    def publish_runtime_tensors(self, version_id: str) -> None:
        """Publish each session under the installed target version."""
        for loader in self._worker_loaders():
            ctx = loader._ctx
            if ctx is not None:
                ctx.identity.CopyFrom(versioned_source_identity(ctx, version_id))
                publish_metadata(ctx)
