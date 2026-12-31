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
from ...load_strategy.draft_gate import DraftPublicationGate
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


def _registered_loader_cls(load_format) -> type | None:
    """The loader class vLLM registered for `load_format`, or None."""
    import vllm.model_executor.model_loader as model_loader

    registry = getattr(model_loader, "_LOAD_FORMAT_TO_MODEL_LOADER", None)
    registered = registry.get(load_format) if isinstance(registry, dict) else None
    return registered if isinstance(registered, type) else None


def _sleep_hook_gap(load_format) -> str | None:
    """Why vLLM's worker will not call this loader's sleep hooks, or None if it will.

    vllm-project/vllm#57011 added `on_sleep`/`on_wake_up`/`reload_model` to
    vLLM's own BaseModelLoader and made `Worker.sleep()`/`wake_up()` call them
    on the loader bound to the model. Before it, MX's overrides are dead code.
    Probed by capability rather than version so nightlies and backports count.

    The worker finds the loader through the binding BaseModelLoader.load_model
    records. vLLM's in-tree ModelExpressModelLoader wrapper binds itself and
    forwards the hooks to MX. MxModelLoader overrides load_model and binds
    itself through the same API, so a load format MX registered as a plugin
    (mapped straight to MxModelLoader) gets the hooks too, as long as vLLM
    exposes that binding API.
    """
    if "on_sleep" not in vars(BaseModelLoader):
        return (
            "the installed vLLM does not call model loader sleep hooks "
            "(needs a vLLM release containing vllm-project/vllm#57011)"
        )
    registered = _registered_loader_cls(load_format)
    if registered is not None and issubclass(registered, MxModelLoader):
        if _vllm_bind_model_loader() is not None:
            return None
        return (
            f"load format {load_format!r} is served by MxModelLoader directly "
            "and the installed vLLM has no bind_model_loader to register it "
            "for the hooks"
        )
    if registered is None or "on_sleep" not in vars(registered):
        return (
            f"load format {load_format!r} is not served by vLLM's in-tree "
            "ModelExpress loader or by MxModelLoader, the loaders that receive "
            "the sleep hooks"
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
            "vllm-project/vllm#57011, or disable sleep mode."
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


def _vllm_bind_model_loader():
    """vLLM's `bind_model_loader`, or None on a vLLM without it."""
    try:
        from vllm.model_executor.model_loader.base_loader import bind_model_loader
    except ImportError:
        return None
    return bind_model_loader


def _bind_model_loader(model: nn.Module, loader: BaseModelLoader) -> None:
    """Record `loader` as the loader that loaded `model`, as vLLM's
    BaseModelLoader.load_model does (vllm-project/vllm#57011).

    Worker.sleep()/wake_up()/reload_weights() find the loader through this
    binding and call its on_sleep/on_wake_up/reload_model. MxModelLoader
    overrides load_model, so without this a plugin-registered load format
    ("mx") never has the hooks called. vLLM's in-tree
    "modelexpress" wrapper binds itself over this entry, which is harmless.
    Older vLLM has no binding API and no hook callers: nothing to do.
    """
    bind_model_loader = _vllm_bind_model_loader()
    if bind_model_loader is not None:
        bind_model_loader(model, loader)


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
        # model_config.model of the last successful main load. vLLM's
        # reload_weights(weights_path=...) rewrites model_config in place, so
        # this is a snapshot of the string, not a reference to the config.
        self._loaded_model: str | None = None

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
        model = self._load_or_reload_model(vllm_config, model_config, prefix)
        _bind_model_loader(model, self)
        return model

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

        `is_checkpoint_format` is vLLM's keyword (BaseModelLoader.reload_model,
        passed by reload_weights()). MX always reloads from its own sources, in
        checkpoint format, so only True is accepted; False raises ValueError
        before anything is touched.

        With MX_MODEL_URI set, a storage reload streams that URI whatever
        `model_config.model` says, so a reload that names another checkpoint
        than the one this loader loaded (reload_weights(weights_path=...))
        raises ValueError instead of streaming the old one under the new name.

        A speculative draft is not reloaded by vLLM, and the reloaded catalog
        holds only the target's tensors: the republished source does not wait
        for a draft pass, and peers do not get the draft from this source after
        a reload.

        When the load format is registered to MxModelLoader (or a subclass),
        this loader binds itself to `model`, so the worker's next sleep() calls
        the hooks of the loader that published the source, even if another
        loader loaded `model`.
        """
        if not is_checkpoint_format:
            raise ValueError(
                "ModelExpress reloads weights from its own sources and does not "
                "support is_checkpoint_format=False"
            )
        model_uri = envs.MX_MODEL_URI
        requested = getattr(model_config, "model", None)
        if (
            model_uri
            and isinstance(self._loaded_model, str)
            and requested != self._loaded_model
        ):
            raise ValueError(
                f"MX_MODEL_URI is set ({model_uri!r}), so a reload streams that "
                f"URI; it cannot reload {requested!r} in place of "
                f"{self._loaded_model!r}"
            )
        if envs.MX_P2P_COLD_START:
            raise RuntimeError("MX cold start does not support model reload")
        if self._last_sleep_level is None:
            self._stop_serving()
        model = self._load_or_reload_model(
            vllm_config, model_config, prefix, model, restore
        )
        registered = _registered_loader_cls(
            getattr(self.load_config, "load_format", None)
        )
        if registered is not None and issubclass(registered, MxModelLoader):
            # Rebind even over another MxModelLoader: this instance published.
            _bind_model_loader(model, self)
        return model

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
        if ctx.is_reload and self._ctx is not None:
            # Snapshot: a refit rewrites the live identity's revision in place.
            ctx.loaded_identity = p2p_pb2.SourceIdentity()
            ctx.loaded_identity.CopyFrom(self._ctx.identity)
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
                ctx.shared_nixl_manager = _nixl_managers.get(ctx.device_id)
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
        elif (
            ctx.p2p_role == "main"
            and not ctx.is_reload
            and _expects_draft_pass(vllm_config, ctx)
        ):
            # vLLM's reload_weights() reloads only the target: no draft pass follows.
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
        try:
            model = self._load_model(
                vllm_config, model_config, prefix, ctx, is_speculative_draft, model
            )
        except BaseException:
            if ctx.donor_lease is not None:
                ctx.donor_lease.stop()
            if main_ctx is not None and main_ctx.donor_lease is not None:
                main_ctx.donor_lease.stop()
            raise
        finally:
            if draft_gate is not None:
                draft_gate.release()
            main_gate_pending = _draft_publication_gates.get(ctx.device_id)
            if ctx.p2p_role == "main" and main_gate_pending is not None:
                main_gate_pending.arm()

        if ctx.p2p_role == "main":
            loaded = getattr(model_config, "model", None)
            self._loaded_model = loaded if isinstance(loaded, str) else None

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
