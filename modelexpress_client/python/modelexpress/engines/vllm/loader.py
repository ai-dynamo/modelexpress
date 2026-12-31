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

import hashlib
import json
import logging
import threading
import time
from contextlib import nullcontext
from itertools import chain

import torch
import torch.nn as nn

from ... import configure_vllm_logging, envs, model_prefetch, p2p_pb2
from ...adapter import StrategyRecoveryError
from ...load_strategy import (
    LoadContext,
    _gather_all_ranks,
    drain_tensor_readers,
    publish_metadata,
    register_tensors,
    run_load_strategy_chain,
    validate_load_strategy_chain,
    unpublish_metadata,
)
from ...load_strategy.draft_gate import DraftPublicationGate
from ...load_strategy.base import _init_nixl_manager, clear_exception_tracebacks
from ...load_strategy.context import is_draft_tensor_name
from ...metrics import enable_metrics, metrics
from ...nixl_transfer import NixlTransferManager
from ...tensor_utils import adopt_bare_tensors, record_symmetric_memory_pointers
from ...vmm.runtime import log_arena_post_load, maybe_enter_vmm_arena
from .adapter import (
    _is_speculative_draft,
    _native_load_config,
    build_vllm_load_context,
    cold_start_expected_workers,
    cold_start_load_config,
    validate_cold_start_format,
)
from .artifacts import (
    _vllm_health_ready,
    _vllm_version,
    install_vllm_cache_artifacts,
    pause_vllm_cache_artifact_publish,
    release_vllm_cache_artifact_buffers,
    schedule_vllm_cache_artifact_publish,
)
from .source_identity import build_source_identity, is_pinned_revision

from vllm.config import ModelConfig, VllmConfig
from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.utils import initialize_model
from vllm.utils.torch_utils import set_default_torch_dtype

logger = logging.getLogger(__name__)


# Global storage for tensor metadata, keyed by device_id (local CUDA ordinal).
_tensor_registry: dict[int, dict[str, torch.Tensor]] = {}
_nixl_managers: dict[int, NixlTransferManager] = {}
_loader_registry: dict[int, MxModelLoader] = {}
# Main-pass publication gates awaiting this device's speculative draft pass.
_draft_publication_gates: dict[int, DraftPublicationGate] = {}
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


def _checkpoint_config(model_config) -> tuple[str, str]:
    def value(name):
        v = getattr(model_config, name, None)
        return v if isinstance(v, str) else ""

    return value("model"), value("model_weights")


def _same_checkpoint(target_config, draft_config) -> bool:
    target_model, target_weights = _checkpoint_config(target_config)
    draft_model, draft_weights = _checkpoint_config(draft_config)
    target_paths = {target_model, target_weights} - {""}
    return (draft_weights or draft_model) in target_paths


def _draft_namespace(ctx: LoadContext, vllm_config) -> str | None:
    """Scope a separate draft to its checkpoint and runtime configuration."""
    return _checkpoint_namespace(ctx.model_config, ctx.identity, vllm_config)


def _checkpoint_namespace(model_config, identity, vllm_config) -> str | None:
    model, weights = _checkpoint_config(model_config)
    revision = getattr(model_config, "revision", None)
    version = _vllm_version()
    if not model or not isinstance(revision, str) or not revision or not version:
        return None
    speculative = getattr(vllm_config, "speculative_config", None)
    method = getattr(speculative, "method", None)
    if not isinstance(method, str) or not method:
        return None
    signature = json.dumps(
        {
            "identity": identity.SerializeToString(deterministic=True).hex(),
            "model": model,
            "weights": weights,
            "revision": revision,
            "vllm": version,
            "method": method,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return f"mx_draft::{hashlib.sha256(signature).hexdigest()}::"


def _model_weights_path(model_config) -> str:
    return getattr(model_config, "model_weights", None) or model_config.model


def _expects_draft_pass(vllm_config, ctx: LoadContext) -> bool:
    """Wait only for an MX draft that can join the main P2P publication."""
    spec = getattr(vllm_config, "speculative_config", None)
    draft = getattr(spec, "draft_model_config", None)
    if (
        not _is_speculative_draft(vllm_config, draft)
        or not ctx.p2p_enabled
        or envs.MX_DISABLE_DRAFT_P2P
    ):
        return False

    draft_load = getattr(spec, "draft_load_config", None)
    if getattr(draft_load, "load_format", None) not in (None, "mx", "modelexpress"):
        return False

    draft_identity = build_source_identity(vllm_config, draft)
    draft_identity.model_name = envs.MX_MODEL_NAME_OVERRIDE or draft.model
    if draft_identity == ctx.identity and _same_checkpoint(ctx.model_config, draft):
        return True
    return (
        envs.MX_ENABLE_SEPARATE_DRAFT_P2P
        and _checkpoint_namespace(draft, draft_identity, vllm_config) is not None
    )


def get_model_loader(device_id: int) -> MxModelLoader | None:
    """Return the ModelExpress loader that completed this device's main load."""
    return _loader_registry.get(device_id)


def _shares_main_storage(model: nn.Module, main_tensors) -> bool:
    ranges = []
    for is_main, tensors in (
        (True, main_tensors),
        (False, chain(model.parameters(), model.buffers())),
    ):
        for tensor in tensors:
            if tensor.device.type == "meta" or not tensor.numel():
                continue
            extent = 1 + sum(
                (size - 1) * stride
                for size, stride in zip(tensor.shape, tensor.stride())
            )
            ranges.append((
                str(tensor.device), tensor.data_ptr(),
                tensor.data_ptr() + extent * tensor.element_size(), is_main,
            ))
    ends = {}
    for device, start, end, is_main in sorted(ranges):
        if start < ends.get((device, not is_main), 0):
            return True
        ends[device, is_main] = max(end, ends.get((device, is_main), 0))
    return False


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
        self._draft_ctx: LoadContext | None = None
        self._draft_publication_pending = False
        self._reload_lock = threading.Lock()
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
        if not self._reload_lock.acquire(blocking=False):
            raise RuntimeError("ModelExpress reload is already in progress")
        try:
            if (
                self._last_sleep_level is None
                and not _is_speculative_draft(vllm_config, model_config)
            ):
                self._stop_serving()
            return self._load_or_reload_model(
                vllm_config, model_config, prefix, model, restore
            )
        finally:
            self._reload_lock.release()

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

        ctx = build_vllm_load_context(vllm_config, model_config, prefix)
        ctx.p2p_role = "draft" if is_speculative_draft else "main"
        ctx.is_reload = model is not None
        if not is_speculative_draft:
            # A draft follows its main model, judged below once main_ctx is known.
            _guard_sleep_without_hooks(self.load_config, model_config, ctx)
        loaded_ctx = self._draft_ctx if is_speculative_draft else self._ctx
        if ctx.is_reload and loaded_ctx is not None:
            # Snapshot: a refit rewrites the live identity's revision in place.
            ctx.loaded_identity = p2p_pb2.SourceIdentity()
            ctx.loaded_identity.CopyFrom(loaded_ctx.identity)
        elif ctx.is_reload and restore and not is_pinned_revision(model_config):
            logger.info(
                f"[Worker {ctx.global_rank}] Restore needs a revision that pins "
                f"the checkpoint, not {ctx.identity.revision!r}; skipping RDMA"
            )
        elif ctx.is_reload and restore:
            ctx.loaded_identity = p2p_pb2.SourceIdentity()
            ctx.loaded_identity.CopyFrom(ctx.identity)
            ctx.require_exact_tensor_catalog = True
            adopt_bare_tensors(model, ctx.accelerator_backend)
        draft_gate: DraftPublicationGate | None = None
        main_ctx = None
        if is_speculative_draft:
            main_loader = _loader_registry.get(ctx.device_id)
            main_ctx = main_loader._ctx if main_loader is not None else None
            if main_ctx is not None:
                # The draft's tensors join the main source, so it serves only
                # when the main model does.
                ctx.serve_p2p_source = main_ctx.serve_p2p_source
            target_config = (
                main_ctx.model_config
                if main_ctx is not None
                else getattr(vllm_config.speculative_config, "target_model_config", None)
            )
            same_checkpoint = target_config is not None and _same_checkpoint(
                target_config, ctx.model_config
            )
            if not same_checkpoint:
                ctx.model_streamer_uri = _model_weights_path(ctx.model_config)
            target_identity = (
                main_ctx.checkpoint_identity or main_ctx.identity
                if main_ctx is not None
                else None
            )
            separate_draft = (
                main_ctx is None or target_identity != ctx.identity or not same_checkpoint
            )
            namespace = _draft_namespace(ctx, vllm_config) if separate_draft else None
            if (
                envs.MX_DISABLE_DRAFT_P2P
                or main_ctx is None
                or not main_ctx.p2p_enabled
                or not ctx.p2p_enabled
                or (separate_draft and not envs.MX_ENABLE_SEPARATE_DRAFT_P2P)
            ):
                ctx.p2p_enabled = False
            elif not separate_draft or namespace is not None:
                ctx.shared_nixl_manager = main_ctx.nixl_manager
                if separate_draft:
                    ctx.p2p_source_identity = main_ctx.identity
                    ctx.draft_tensor_namespace = namespace
            else:
                logger.info("Separate draft identity is incomplete; skipping P2P")
                ctx.p2p_enabled = False
            draft_gate = _draft_publication_gates.pop(ctx.device_id, None)
        if envs.MX_ARTIFACT_READY_URL.strip():
            # The engine is not healthy until the draft has loaded too, so this
            # already keeps the main publication hidden until then.
            ctx.source_ready_fn = lambda: _vllm_health_ready(ctx)
        elif ctx.p2p_role == "main" and _expects_draft_pass(vllm_config, ctx):
            main_gate = DraftPublicationGate()
            _draft_publication_gates[ctx.device_id] = main_gate
            ctx.source_ready_fn = main_gate.is_open
        if ctx.p2p_role == "main" and ctx.p2p_enabled:
            self._ctx = ctx

        logger.info(
            f"[Worker {ctx.global_rank}] MxModelLoader starting "
            f"(model={ctx.identity.model_name}, p2p_enabled={ctx.p2p_enabled}, "
            f"p2p_role={ctx.p2p_role})"
        )
        reload_owner = None
        draft_prepared = False
        try:
            if ctx.is_reload and is_speculative_draft:
                preparation_failure: Exception | None = None
                try:
                    if main_ctx is not None and main_ctx.p2p_enabled and (
                        main_ctx.nixl_manager is not None
                        or main_loader._draft_publication_pending
                        or (
                            loaded_ctx is not None
                            and loaded_ctx.shared_nixl_manager is not None
                        )
                    ):
                        if (
                            main_loader is not self
                            and not main_loader._reload_lock.acquire(blocking=False)
                        ):
                            raise RuntimeError("Main publication is already being reloaded")
                        reload_owner = main_loader
                        if (
                            main_loader._ctx is not main_ctx
                            or _loader_registry.get(ctx.device_id) is not main_loader
                        ):
                            raise RuntimeError("Main publication changed before draft reload")
                        if loaded_ctx is None and any(
                            is_draft_tensor_name(name) for name in main_ctx.tensors
                        ):
                            raise RuntimeError("Cannot reload without the previous draft catalog")
                        draft_names = loaded_ctx.tensors if loaded_ctx is not None else {}
                        main_tensors = (
                            tensor for name, tensor in main_ctx.tensors.items()
                            if name not in draft_names
                        )
                        if _shares_main_storage(model, main_tensors):
                            raise RuntimeError("Draft reload shares storage with the main model")
                        reload_owner._prepare_draft_reload(loaded_ctx, main_ctx)
                        draft_prepared = True
                        ctx.shared_nixl_manager = main_ctx.nixl_manager
                except Exception as exc:
                    preparation_failure = exc
                errors = _gather_all_ranks(
                    "prepare:draft_reload",
                    str(preparation_failure) if preparation_failure is not None else None,
                    ctx,
                )
                if preparation_failure is not None:
                    raise preparation_failure
                for rank, error in enumerate(errors):
                    if error is not None:
                        raise StrategyRecoveryError(
                            f"[Worker {ctx.global_rank}] Rank {rank} could not "
                            f"prepare draft reload: {error}"
                        )
                self._draft_ctx = None
            model = self._load_model(
                vllm_config, model_config, prefix, ctx, is_speculative_draft, model
            )
            if is_speculative_draft:
                self._draft_ctx = ctx
                if reload_owner is not None and main_ctx.nixl_manager is not None:
                    # Publish only draft tensors that were registered. When the
                    # draft's registration fails, the main tensors are
                    # republished alone, as in initial loading.
                    if ctx.nixl_manager is not None:
                        main_ctx.tensors.update(ctx.tensors)
                    elif ctx.p2p_enabled:
                        logger.warning(
                            "Draft tensors were not registered; republishing "
                            "the main model without draft descriptors"
                        )
                    _tensor_registry[ctx.device_id] = main_ctx.tensors
                    publish_metadata(main_ctx)
                    reload_owner._draft_publication_pending = False
                    try:
                        schedule_vllm_cache_artifact_publish(main_ctx)
                    except Exception:
                        logger.warning("Failed to resume vLLM cache publication", exc_info=True)
        except BaseException as exc:
            if draft_prepared:
                clear_exception_tracebacks(exc)
                manager = main_ctx.nixl_manager
                if manager is not None:
                    try:
                        manager.shutdown()
                    except Exception:
                        # Report the load failure itself. Keep the reference
                        # so the next strict stop retries the shutdown.
                        logger.exception(
                            "Failed to shut down the unpublished shared NIXL "
                            "manager after a failed draft reload"
                        )
                    else:
                        main_ctx.nixl_manager = None
                _nixl_managers.pop(ctx.device_id, None)
                ctx.nixl_manager = None
                ctx.shared_nixl_manager = None
            if ctx.donor_lease is not None:
                ctx.donor_lease.stop()
            if main_ctx is not None and main_ctx.donor_lease is not None:
                main_ctx.donor_lease.stop()
            raise
        finally:
            if reload_owner is not None and reload_owner is not self:
                reload_owner._reload_lock.release()
            if draft_gate is not None:
                draft_gate.release()
            main_gate_pending = _draft_publication_gates.get(ctx.device_id)
            if ctx.p2p_role == "main" and main_gate_pending is not None:
                main_gate_pending.arm()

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
        is_speculative_draft: bool,
        model: nn.Module | None = None,
    ) -> nn.Module:
        # A speculative draft loads through this same path and finishes far
        # sooner than the model the user asked for, so timing them together
        # makes the p99 of neither meaningful. Asked directly rather than
        # inferred from p2p_enabled: that flag happens to agree today, but it is
        # a capability switch and any future reason to clear it would silently
        # relabel real loads as drafts.
        model_role = "draft" if is_speculative_draft else "main"

        # L0 wraps everything below, and the four L1 phases inside it are
        # disjoint, so their sum is bounded by the total by construction. The
        # timers only bracket existing calls; nothing here changes load order.
        model_id = ctx.identity.model_name
        with (
            metrics.time_load("vllm", model_id, model_role),
            record_symmetric_memory_pointers(),
        ):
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

                    if ctx.p2p_enabled and ctx.p2p_role == "draft":
                        if ctx.nixl_manager is not None:
                            # Extend the main load's manifest.
                            _tensor_registry.setdefault(ctx.device_id, {}).update(
                                ctx.tensors
                            )
                    elif ctx.p2p_enabled:
                        _loader_registry[ctx.device_id] = self
                        self._draft_publication_pending = False
                        _tensor_registry[ctx.device_id] = ctx.tensors
                        if ctx.nixl_manager is not None:
                            _nixl_managers[ctx.device_id] = ctx.nixl_manager
                        else:
                            _nixl_managers.pop(ctx.device_id, None)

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
        self._last_sleep_level = level
        self._stop_serving()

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

        last_sleep_level = self._last_sleep_level
        self._last_sleep_level = None
        if self._ctx is None or last_sleep_level != 1:
            return

        if self._ctx.nixl_manager is None:
            register_tensors(None, self._ctx, reuse_discovered=True)
        publish_metadata(self._ctx)

    def _stop_serving(self, *, strict: bool = False) -> None:
        """Withdraw the publication and release the NIXL agent, if serving."""
        ctx = self._ctx
        if ctx is None:
            return

        if strict:
            drain_tensor_readers(ctx, timeout=envs.MX_TRANSFER_TIMEOUT)
        with pause_vllm_cache_artifact_publish(ctx) if strict else nullcontext():
            unpublish_metadata(ctx, **({"strict": True} if strict else {}))
            if ctx.donor_lease is not None:
                ctx.donor_lease.stop()
                ctx.donor_lease = None
            if strict:
                release_vllm_cache_artifact_buffers(ctx.device_id)
            if ctx.nixl_manager is not None:
                ctx.nixl_manager.shutdown()
                ctx.nixl_manager = None

    def _prepare_draft_reload(
        self, draft_ctx: LoadContext | None, ctx: LoadContext,
    ) -> None:
        self._stop_serving(strict=True)
        self._draft_publication_pending = True
        _nixl_managers.pop(ctx.device_id, None)
        if draft_ctx is not None:
            for name in draft_ctx.tensors:
                ctx.tensors.pop(name, None)
            draft_ctx.nixl_manager = None
            draft_ctx.shared_nixl_manager = None
        manager = None
        try:
            manager = _init_nixl_manager(
                ctx.global_rank, ctx.device_id, "auto",
                envs.MX_METADATA_PORT + ctx.device_id, ctx.accelerator_backend,
            )
            manager.register_tensors(ctx.tensors, force_per_tensor=True)
        except BaseException as exc:
            if manager is not None:
                try:
                    manager.shutdown()
                except Exception as cleanup_error:
                    raise StrategyRecoveryError(
                        f"Failed to clean up shared NIXL manager: {cleanup_error}"
                    ) from cleanup_error
            if not isinstance(exc, Exception) or isinstance(exc, StrategyRecoveryError):
                raise
            clear_exception_tracebacks(exc)
            logger.warning(
                "Failed to rebuild shared NIXL registration; continuing reload without P2P: %s",
                exc,
            )
            return
        ctx.nixl_manager = manager
        _nixl_managers[ctx.device_id] = manager
        _tensor_registry[ctx.device_id] = ctx.tensors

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
        """Return the inference P2P worker ID after a completed main load."""
        if self._ctx is not None:
            return self._ctx.worker_id
        return None

    def unpublish_runtime_tensors(self) -> None:
        """Withdraw this loader's runtime tensors before an active refit."""
        if self._ctx is not None:
            drain_tensor_readers(
                self._ctx,
                timeout=envs.MX_TRANSFER_TIMEOUT,
            )
            unpublish_metadata(self._ctx)

    def publish_runtime_tensors(self, version_id: str) -> None:
        """Publish this loader's installed runtime tensors at an exact version."""
        if self._ctx is not None:
            self._ctx.identity.revision = version_id
            publish_metadata(self._ctx)
