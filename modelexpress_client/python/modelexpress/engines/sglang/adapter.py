# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SGLang implementation of the ModelExpress engine adapter contract."""

from __future__ import annotations

import copy
import gc
import logging
import uuid
from importlib.metadata import version as pkg_version
from typing import TYPE_CHECKING, Iterator

import torch

from ... import envs, p2p_pb2
from ...accelerators import accelerator_backend_for
from ...adapter import EngineAdapter
from ...load_strategy.context import LoadContext, LoadResult
from ...metadata.client_factory import create_metadata_client
from ...tensor_utils import (
    adopt_hidden_tensors,
    capture_tensor_attrs,
    collect_module_tensors,
)
from .draft_weights import draft_weight_adapter_for
from .readiness import sglang_server_readiness
from .runtime_state import finalize_runtime_state, prepare_runtime_tensors

logger = logging.getLogger("modelexpress.engines.sglang.adapter")

if TYPE_CHECKING:
    from sglang.srt.configs.device_config import DeviceConfig
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.runtime_context import ParallelContext

    from ...types import TensorDescriptor


class SglangAdapter(EngineAdapter):
    """Adapter that maps strategy hooks onto SGLang's native loader APIs."""

    supports_adaptive_p2p = True

    def __init__(
        self,
        load_config: LoadConfig,
        model_config: ModelConfig,
        device_config: DeviceConfig,
    ):
        self.load_config = load_config
        self.model_config = model_config
        self.device_config = device_config
        self.target_device = torch.device(device_config.device)
        self.accelerator_backend = accelerator_backend_for(self.target_device)
        self.is_reload = False

    def build_identity(self) -> p2p_pb2.SourceIdentity:
        return build_sglang_source_identity(
            model_config=self.model_config,
            load_config=self.load_config,
        )

    def uses_main_checkpoint(self) -> bool:
        return _draft_uses_main_checkpoint(self.model_config)

    def get_worker_rank(self) -> int:
        return _get_sglang_worker_rank(self.load_config)

    def get_global_rank(self) -> int:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return int(torch.distributed.get_rank())
        return self.get_worker_rank()

    def get_local_rank(self) -> int:
        """Return this worker's rank within its local node."""
        if not (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        ):
            return 0

        parallel = _get_sglang_parallel_context()
        if parallel is not None:
            return int(parallel.world_group.local_rank)

        from sglang.srt.distributed import parallel_state

        return int(parallel_state.get_world_group().local_rank)

    def all_gather_state(self, state) -> tuple[object, ...]:
        """Agree across the ranks participating in this model load."""
        draft = is_sglang_draft_model(self.model_config)
        return self.gather_load_state(
            state, draft_load_config=self.load_config if draft else None
        )

    @staticmethod
    def gather_load_state(
        state, *, draft_load_config: LoadConfig | None = None
    ) -> tuple[object, ...]:
        """Also used for the main configuration vote before an adapter exists."""
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return (state,)

        group = _sglang_load_group(draft_load_config)
        if group.world_size == 1:
            return (state,)
        states = [None] * group.world_size
        torch.distributed.all_gather_object(states, state, group=group.cpu_group)
        return tuple(states)

    def get_device_id(self) -> int:
        gpu_id = getattr(self.device_config, "gpu_id", None)
        if gpu_id is not None:
            return int(gpu_id)
        if self.target_device.index is not None:
            return int(self.target_device.index)
        return 0

    def get_target_device(self) -> torch.device:
        return self.target_device

    def is_cuda_alike(self) -> bool:
        from sglang.srt.utils import is_cuda_alike

        return bool(is_cuda_alike())

    @staticmethod
    def _exclude_hidden_tensor_object(obj: object) -> bool:
        """Keep distributed process groups and communicators local."""
        module = (type(obj).__module__ or "") + "."
        return module.startswith(
            (
                "sglang.srt.distributed.",
                "sglang.srt.layers.communication.",
                "torch.distributed.",
            )
        )

    @staticmethod
    def _unquantized_moe_permute_cache_ids(model: torch.nn.Module) -> set[int]:
        """Ids of UnquantizedFusedMoEMethod._cache_permute_indices dicts.

        Permute-index cache, not weights: restore clears them, so only warm donors
        have entries. Other methods (Mxfp4MoEMethod) still need theirs. The scan
        offers only attribute values to the exclude predicate, never their
        owner, so the dicts are matched by identity through their owning module.
        """
        return {
            id(cache)
            for module in model.modules()
            if type(module).__name__ == "UnquantizedFusedMoEMethod"
               and isinstance(cache := vars(module).get("_cache_permute_indices"), dict)
        }

    def discovers_host_parameters(self) -> bool:
        return True

    def discover_tensors(self, result: LoadResult) -> dict[str, torch.Tensor]:
        """Collect transferable tensors while preserving process-local state."""
        if result.model is None:
            raise RuntimeError("SGLang tensor discovery requires result.model")
        # capture_tensor_attrs() only promotes bare Tensor attributes assigned
        # onto Modules (self.w_kc = tensor). Accelerator tensors stashed inside
        # containers on non-Module objects - dicts, lists, nested dataclasses -
        # stay invisible to named_parameters()/named_buffers() and so never
        # reach the manifest. Kimi-K3 is full of them: on the vLLM path the same
        # scan adopts 553 per rank, 368 of which live in one dict
        # (Mxfp4MoEMethod._cache_permute_indices, keyed by tuples), plus an
        # attention-backend workspace buffer. A target that never receives them
        # runs forward with whatever its own init left behind.
        #
        # This adds _mx_* names to the manifest, so source and target must run
        # the same ModelExpress version; mixing old and new manifests fails
        # tensor matching.
        permute_cache_ids = self._unquantized_moe_permute_cache_ids(result.model)

        def exclude(obj: object) -> bool:
            return id(obj) in permute_cache_ids or self._exclude_hidden_tensor_object(obj)

        adopt_hidden_tensors(
            result.model,
            self.accelerator_backend,
            exclude=exclude,
        )
        tensors = collect_module_tensors(
            result.model,
            self.accelerator_backend,
            preserve_local=_humming_runtime_locks(result.model),
            include_host_parameters=self.discovers_host_parameters(),
        )
        if is_sglang_draft_model(self.model_config):
            selector = draft_weight_adapter_for(
                type(result.model).__name__, role="draft", model=result.model
            )
            if selector is not None:
                tensors = selector.publishable(result.model, tensors)
        return tensors

    def requires_exact_tensor_catalog(self) -> bool:
        """Require complete catalogs to keep quantization state consistent."""
        return True

    def before_rdma_receive(self, result: LoadResult) -> LoadResult:
        with capture_tensor_attrs(self.accelerator_backend):
            result = self._post_load_weights(result)
            return self._process_weights_after_loading(result)

    def prepare_rdma_target_from_manifest(
        self, result: LoadResult, source_tensors: list[TensorDescriptor]
    ) -> None:
        if result.model is None:
            raise RuntimeError("SGLang runtime preparation requires result.model")
        prepare_runtime_tensors(result.model, source_tensors)

    def after_rdma_receive(self, result: LoadResult) -> LoadResult:
        if result.model is None:
            raise RuntimeError("SGLang runtime finalization requires result.model")
        finalize_runtime_state(result.model)
        return result

    def apply_weight_iter(
        self,
        result: LoadResult,
        weights_iter: Iterator[tuple[str, torch.Tensor]],
    ) -> LoadResult:
        if result.model is None:
            raise RuntimeError("SGLang weight iterator loading requires result.model")
        try:
            from sglang.srt.model_loader.loader import DefaultModelLoader
        except ImportError:
            DefaultModelLoader = None
        # Added in SGLang 0.5.20.
        load_weights_only = getattr(DefaultModelLoader, "load_weights_only", None)
        with capture_tensor_attrs(self.accelerator_backend):
            if load_weights_only is None:
                result.model.load_weights(weights_iter)
            else:
                # SGLang's own loaders go through load_weights_only, which
                # renames checkpoint tensors the model expects under another
                # name (MXFP8 .weight_scale -> .weight_scale_inv) before
                # model.load_weights.
                load_weights_only(result.model, weights_iter, self.target_device)
        return result

    def build_model_streamer_weight_iter(
        self,
        model_uri: str,
        model: torch.nn.Module | None = None,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        if model is None:
            raise RuntimeError("SGLang ModelStreamer loading requires result.model")

        is_draft = is_sglang_draft_model(self.model_config)
        selector = draft_weight_adapter_for(
            type(model).__name__, role="draft" if is_draft else "main", model=model
        )
        from sglang.srt.configs.load_config import LoadFormat
        from sglang.srt.model_loader.loader import RunaiModelStreamerLoader

        stream_config = copy.copy(self.load_config)
        _set_load_config_attr(stream_config, "load_format", LoadFormat.RUNAI_STREAMER)
        extra_config = dict(
            getattr(stream_config, "model_loader_extra_config", None) or {}
        )
        if is_draft and _is_stage_local_draft(self.load_config):
            # Run:ai's distributed reader discovers ranks across the whole world.
            extra_config["distributed"] = False
        elif self._model_streamer_distributed_enabled():
            extra_config["distributed"] = True
        _set_load_config_attr(stream_config, "model_loader_extra_config", extra_config)

        stream_model_config = copy.copy(self.model_config)
        _set_load_config_attr(stream_model_config, "model_weights", model_uri)

        if selector is not None:
            # Import lazily: the MX SGLang adapter must remain importable when
            # SGLang is not installed.
            from .role_aware_streamer import RoleAwareModelStreamerLoader

            loader = RoleAwareModelStreamerLoader(
                stream_config,
                model_uri=model_uri,
                selector=selector,
                role="draft" if is_draft else "main",
                rank=self.get_global_rank(),
            )
        else:
            loader = RunaiModelStreamerLoader(stream_config)
        loader.target_device_str = str(self.target_device)
        yield from loader._get_all_weights(stream_model_config, model)

    def build_instanttensor_weight_iter(
        self,
        model: torch.nn.Module | None = None,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        if model is None:
            raise RuntimeError("SGLang InstantTensor loading requires result.model")

        from sglang.srt.configs.load_config import LoadFormat
        from sglang.srt.model_loader.loader import DefaultModelLoader

        instanttensor_format = getattr(LoadFormat, "INSTANTTENSOR", None)
        if instanttensor_format is None:
            raise RuntimeError("SGLang InstantTensor loading requires SGLang >= 0.5.22")

        # SGLang's DefaultModelLoader selects instanttensor_weights_iterator when
        # load_format is INSTANTTENSOR; _get_all_weights() resolves the model's own
        # safetensors and the iterator loads them across the TP group.
        it_config = copy.copy(self.load_config)
        _set_load_config_attr(it_config, "load_format", instanttensor_format)
        # SGLang hands model_loader_extra_config to InstantTensor unchecked, so
        # drop the options meant for the safetensors loader the engine was
        # configured with; InstantTensor would reject them.
        extra_config = {
            key: value
            for key, value in (
                getattr(it_config, "model_loader_extra_config", None) or {}
            ).items()
            if key not in {"enable_multithread_load", "num_threads", "enable_gds"}
        }
        _set_load_config_attr(it_config, "model_loader_extra_config", extra_config)
        return DefaultModelLoader(it_config)._get_all_weights(self.model_config, model)

    def after_weight_iter_load(
        self,
        result: LoadResult,
        *,
        finalized_modules: dict[str, torch.nn.Module] | None = None,
    ) -> LoadResult:
        # Release the loader's cached staging memory before post-processing, as
        # SGLang's DefaultModelLoader.load_weights_only does. Otherwise tensors
        # created by process_weights_after_loading can land in those cached
        # segments and keep them reserved, shrinking the KV cache.
        self.accelerator_backend.empty_cache()
        with capture_tensor_attrs(self.accelerator_backend):
            if finalized_modules is None:
                return self._process_weights_after_loading(result)
            return self._process_weights_after_loading(result, finalized_modules)

    def load_with_checkpoint_capture(self, result: LoadResult, transform) -> LoadResult:
        return self.load_via_native(result, weight_iter_transform=transform)

    def load_via_native(self, result: LoadResult, *, weight_iter_transform=None) -> LoadResult:
        if result.model is None:
            raise RuntimeError("SGLang native loading requires result.model")

        from sglang.srt.configs.load_config import LoadFormat
        from sglang.srt.model_loader.loader import DefaultModelLoader

        disk_config = copy.copy(self.load_config)
        disk_config.load_format = LoadFormat.AUTO
        disk_loader = DefaultModelLoader(disk_config)
        weights_iter = disk_loader._get_all_weights(self.model_config, result.model)
        if weight_iter_transform is not None:
            weights_iter = weight_iter_transform(weights_iter)
        # Same capture as the target path so the source publishes the derived
        # MLA tensors under matching buffer names (symmetric manifest).
        with capture_tensor_attrs(self.accelerator_backend):
            if self.is_reload:
                DefaultModelLoader.load_weights_only(
                    result.model, weights_iter, self.target_device,
                )
            else:
                DefaultModelLoader.load_weights_and_postprocess(
                    result.model, weights_iter, self.target_device,
                )
        return result

    def begin_streaming_reload(self, result: LoadResult) -> None:
        """Restore checkpoint-format weights in place."""
        if result.model is None:
            raise RuntimeError("SGLang streaming reload requires result.model")
        from sglang.srt.model_loader.loader import DefaultModelLoader

        DefaultModelLoader.restore_weights_before_loading(
            result.model, self.target_device
        )

    def end_streaming_reload(self, result: LoadResult) -> None:
        """Re-run quantization post-processing on the reloaded weights."""
        if result.model is None:
            raise RuntimeError("SGLang streaming reload requires result.model")
        from sglang.srt.model_loader.loader import DefaultModelLoader

        with capture_tensor_attrs(self.accelerator_backend):
            DefaultModelLoader.postprocess_weights(result.model, self.target_device)

    def reinit_for_retry(self, result: LoadResult) -> LoadResult:
        from sglang.srt.model_loader.loader import (
            _get_quantization_config,
            _initialize_model,
        )
        from sglang.srt.model_loader.utils import set_default_torch_dtype

        model = result.model
        if model is None:
            raise RuntimeError("SGLang retry reinitialization requires result.model")
        if result.value is not model:
            raise RuntimeError(
                "SGLang retry reinitialization requires result.value and "
                "result.model to reference the same model root"
            )

        publishable = result.publishable
        metadata = result.metadata
        result.value = None
        result.model = None

        # SGLang's RemoteInstanceModelLoader and MxModelLoader both retain the
        # root model object while this hook runs. Deleting LoadResult references
        # cannot release its parameters, so constructing a replacement directly
        # would temporarily allocate two full models. Preserve the externally
        # owned root identity, but first turn it into an empty shell so the old
        # CUDA allocations can be reclaimed before initialization starts.
        model.__dict__.clear()
        gc.collect()
        self.accelerator_backend.empty_cache()

        logger.info(
            "[Worker %s] Re-initializing SGLang model state in-place after "
            "failed strategy",
            self.get_global_rank(),
        )
        quant_config = _get_quantization_config(self.model_config, self.load_config)
        # Match SGLang's initial load path so retry parameters use the model's
        # configured dtype instead of PyTorch's default float32.
        try:
            with set_default_torch_dtype(self.model_config.dtype):
                with self.target_device:
                    fresh_model = _initialize_model(
                        self.model_config,
                        self.load_config,
                        quant_config,
                    )
            if type(fresh_model) is not type(model):
                raise RuntimeError(
                    "SGLang retry initialization returned a different model type: "
                    f"expected {type(model).__qualname__}, "
                    f"got {type(fresh_model).__qualname__}"
                )
        except BaseException:
            # The old parameter graph was intentionally released before fresh
            # initialization and cannot be restored without retaining the HBM
            # that caused duplicate-model OOM. Restore the envelope to the
            # engine-owned empty root so callers do not observe None, then let
            # the original failure abort startup rather than attempting another
            # strategy with an invalid model.
            result.value = model
            result.model = model
            result.publishable = publishable
            result.metadata = metadata
            raise

        # Both roots briefly reference the same new children, so there is still
        # only one set of parameter storage. The externally owned root remains
        # valid after the temporary fresh root is dropped.
        model.__dict__.update(fresh_model.__dict__)
        del fresh_model
        result.value = model
        result.model = model
        result.publishable = publishable
        result.metadata = metadata
        return result

    def _process_weights_after_loading(
        self,
        result: LoadResult,
        finalized_modules: dict[str, torch.nn.Module] | None = None,
    ) -> LoadResult:
        if result.model is None:
            raise RuntimeError("SGLang post-load processing requires result.model")

        from sglang.srt.model_loader.loader import device_loading_context

        pending = dict(finalized_modules or {})
        for name, module in result.model.named_modules():
            if name in pending:
                if pending.pop(name) is not module:
                    raise RuntimeError(f"replaced finalized module {name}")
                continue
            quant_method = getattr(module, "quant_method", None)
            if quant_method is not None:
                with device_loading_context(module, self.target_device):
                    quant_method.process_weights_after_loading(module)
        if pending:
            raise RuntimeError("missing finalized modules")
        return result

    def _post_load_weights(self, result: LoadResult) -> LoadResult:
        if result.model is None:
            raise RuntimeError("SGLang post-load fixup requires result.model")
        _call_sglang_post_load_weights(result.model)
        return result

    def _model_streamer_distributed_enabled(self) -> bool:
        tp_size = int(getattr(self.build_identity(), "tensor_parallel_size", 1) or 1)
        return (
            tp_size > 1
            and self.is_cuda_alike()
            and envs.MX_MS_DISTRIBUTED
        )


def _humming_runtime_locks(model: torch.nn.Module) -> Iterator[torch.Tensor]:
    """Find Stream-K barriers owned by layers prepared by Humming."""
    for layer in model.modules():
        if not getattr(layer, "humming_metas", None):
            continue
        for name, buffer in layer.named_buffers(recurse=False):
            if name == "locks":
                yield buffer
                break


def _set_load_config_attr(obj, name: str, value) -> None:
    try:
        setattr(obj, name, value)
    except AttributeError:
        object.__setattr__(obj, name, value)


def _call_sglang_post_load_weights(model: torch.nn.Module) -> None:
    post_load_weights = getattr(model, "post_load_weights", None)
    if callable(post_load_weights):
        post_load_weights()
        return

    for child in model.children():
        post_load_weights = getattr(child, "post_load_weights", None)
        if callable(post_load_weights):
            post_load_weights()


def is_sglang_draft_model(model_config: ModelConfig) -> bool:
    """True for SGLang's speculative draft ModelRunner load.

    The draft worker builds its ModelConfig with ``is_draft_model=True`` and,
    unless ``speculative_draft_load_format`` says otherwise, loads through the
    same ``remote_instance`` path as the target, on the same GPU.
    """
    return bool(getattr(model_config, "is_draft_model", False))


def _draft_model_index(load_config: LoadConfig | None) -> int:
    index = getattr(load_config, "draft_model_idx", None)
    if index is None:
        index = 0
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("draft_model_idx must be a non-negative integer")
    return index


def _draft_port_offset(load_config: LoadConfig, index: int, device_id: int) -> int:
    if getattr(load_config, "modelexpress_transport", "nixl") != "nixl":
        return 0

    stride = envs.MX_DRAFT_PORT_OFFSET
    device_count = max(device_id + 1, torch.cuda.device_count())
    if stride <= abs(envs.MX_METADATA_PORT - envs.MX_WORKER_GRPC_PORT) + device_count:
        raise ValueError("MX_DRAFT_PORT_OFFSET must separate the per-model port ranges")
    offset = stride * (index + 1)
    for base in (envs.MX_METADATA_PORT, envs.MX_WORKER_GRPC_PORT):
        if not 0 < base + offset + device_id < 65536:
            raise ValueError(
                "Draft metadata port is outside 1..65535; adjust MX_DRAFT_PORT_OFFSET"
            )
    return offset


def build_sglang_source_identity(
    model_config: ModelConfig,
    load_config: LoadConfig | None = None,
) -> p2p_pb2.SourceIdentity:
    """Build a ModelExpress SourceIdentity from SGLang model state."""
    try:
        mx_version = pkg_version("modelexpress")
    except Exception:
        mx_version = "0.0.0"

    extra_parameters = {}
    if is_sglang_draft_model(model_config):
        extra_parameters = {
            "model_role": "draft",
            "draft_model_idx": str(_draft_model_index(load_config)),
        }

    return p2p_pb2.SourceIdentity(
        mx_version=mx_version,
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_WEIGHTS,
        model_name=_get_model_name(model_config),
        backend_framework=p2p_pb2.BACKEND_FRAMEWORK_SGLANG,
        tensor_parallel_size=_get_parallel_size(
            "get_tensor_model_parallel_world_size"
        ),
        pipeline_parallel_size=_get_parallel_size(
            "get_pipeline_model_parallel_world_size"
        ),
        expert_parallel_size=_get_parallel_size(
            "get_moe_expert_parallel_world_size"
        ),
        dtype=_get_dtype(model_config),
        quantization=_get_quantization(model_config),
        revision=_get_revision(model_config),
        extra_parameters=extra_parameters,
    )


def _get_model_name(model_config: ModelConfig) -> str:
    return str(
        getattr(
            model_config,
            "model_path",
            getattr(model_config, "model", ""),
        )
    )


def _get_dtype(model_config: ModelConfig) -> str:
    dtype = getattr(model_config, "dtype", "")
    return str(dtype).replace("torch.", "")


def _get_quantization(model_config: ModelConfig) -> str:
    return str(getattr(model_config, "quantization", "") or "")


def _get_revision(model_config: ModelConfig) -> str:
    if is_sglang_draft_model(model_config):
        override = envs.MX_DRAFT_MODEL_REVISION
        if not override and _draft_uses_main_checkpoint(model_config):
            override = envs.MX_MODEL_REVISION
    else:
        override = envs.MX_MODEL_REVISION
    if override:
        return override
    return str(getattr(model_config, "revision", "") or "")


def _draft_uses_main_checkpoint(model_config: ModelConfig) -> bool:
    """Compare resolved checkpoints and URI overrides without a main loader."""
    if not is_sglang_draft_model(model_config):
        return False
    try:
        from sglang.srt.runtime_context import get_model, get_spec
    except ImportError:
        try:
            from sglang.srt.server_args import get_global_server_args

            main = spec = get_global_server_args()
        except (ImportError, ValueError):
            return False
    else:
        try:
            main, spec = get_model(), get_spec()
        except ValueError:
            return False

    draft_path = spec.speculative_draft_model_path or main.model_path
    draft_revision = spec.speculative_draft_model_revision or main.revision
    main_uri = envs.MX_MODEL_URI or main.model_path
    draft_uri = envs.MX_DRAFT_MODEL_URI or main_uri
    return (
        draft_path == main.model_path
        and draft_revision == main.revision
        and draft_uri == main_uri
    )


def _get_sglang_parallel_context() -> ParallelContext | None:
    """Use the scoped parallel API when provided by SGLang."""
    try:
        from sglang.srt.runtime_context import get_parallel
    except ModuleNotFoundError as exc:
        if exc.name != "sglang.srt.runtime_context":
            raise
        return None
    return get_parallel()


def _sglang_load_group(draft_load_config: LoadConfig | None):
    # EAGLE saves the last stage's TP group before draft_pp_context hides
    # the pipeline and draft_tp_context can narrow TP. The default is an enum.
    saved = getattr(draft_load_config, "load_group", None)
    if hasattr(saved, "cpu_group"):
        return saved

    parallel = _get_sglang_parallel_context()
    if parallel is not None:
        if draft_load_config is None:
            return parallel.world_group
        pp_size = parallel.pp_size
        if pp_size == 1 and not hasattr(draft_load_config, "load_group"):
            # SGLang 0.5.21 masks PP too, but has no saved load group.
            from sglang.srt.runtime_context import get_context

            config_bag = getattr(get_context(), "config_bag", None)
            if config_bag is not None:
                pp_size = config_bag("parallel").pp_size
        return parallel.tp_group if pp_size > 1 else parallel.world_group

    from sglang.srt.distributed import parallel_state

    if (
        draft_load_config is not None
        and parallel_state.get_pipeline_model_parallel_world_size() > 1
    ):
        return parallel_state.get_tp_group()
    return parallel_state.get_world_group()


def _is_stage_local_draft(load_config: LoadConfig) -> bool:
    """Check the participating group since draft_pp_context can hide PP."""
    return (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and _sglang_load_group(load_config).world_size < torch.distributed.get_world_size()
    )


def _get_parallel_size(name: str) -> int:
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return 1

    parallel = _get_sglang_parallel_context()
    if parallel is not None:
        field = {
            "get_tensor_model_parallel_world_size": "tp_size",
            "get_pipeline_model_parallel_world_size": "pp_size",
            "get_moe_expert_parallel_world_size": "moe_ep_size",
        }[name]
        return int(getattr(parallel, field))

    from sglang.srt.distributed import parallel_state

    return int(getattr(parallel_state, name)())


def _get_sglang_worker_rank(load_config: LoadConfig) -> int:
    """Return the SGLang model-parallel shard key, excluding DP replicas."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return int(getattr(load_config, "tp_rank", 0) or 0)

    parallel = _get_sglang_parallel_context()
    if parallel is not None:
        return int(parallel.pp_rank) * int(parallel.tp_size) + int(parallel.tp_rank)

    from sglang.srt.distributed import parallel_state

    tp_rank = int(parallel_state.get_tensor_model_parallel_rank())
    pp_rank = int(parallel_state.get_pipeline_model_parallel_rank())
    tp_size = int(parallel_state.get_tensor_model_parallel_world_size())
    return pp_rank * tp_size + tp_rank


def build_sglang_load_context(
    load_config: LoadConfig,
    model_config: ModelConfig,
    device_config: DeviceConfig,
) -> LoadContext:
    """Build a LoadContext from SGLang config objects."""

    from . import artifacts

    adapter = SglangAdapter(load_config, model_config, device_config)
    worker_rank = adapter.get_worker_rank()
    global_rank = adapter.get_global_rank()
    server_url = getattr(load_config, "modelexpress_url", None)
    readiness = sglang_server_readiness()
    device_id = adapter.get_device_id()
    is_draft = is_sglang_draft_model(model_config)
    index = _draft_model_index(load_config) if is_draft else 0
    p2p_enabled = not (is_draft and envs.MX_DISABLE_DRAFT_P2P)
    port_offset = _draft_port_offset(load_config, index, device_id) if is_draft and p2p_enabled else 0
    ctx = LoadContext(
        model_config=model_config,
        load_config=load_config,
        target_device=adapter.get_target_device(),
        global_rank=global_rank,
        worker_rank=worker_rank,
        local_rank=adapter.get_local_rank(),
        device_id=device_id,
        p2p_role="draft" if is_draft else "main",
        publication_namespace=f"sglang-draft-{index}" if is_draft else "",
        port_offset=port_offset,
        p2p_enabled=p2p_enabled,
        identity=adapter.build_identity(),
        mx_client=create_metadata_client(
            worker_rank=worker_rank,
            server_url=server_url,
            port_offset=port_offset,
            # The last stage keeps its device placement when SGLang resets
            # the draft's PP rank. Match the listener in metadata.publish.
            listener_device_id=(
                device_id if port_offset and _is_stage_local_draft(load_config) else None
            ),
        ),
        worker_id=uuid.uuid4().hex[:8],
        adapter=adapter,
        accelerator_backend=adapter.accelerator_backend,
    )
    ctx.artifact_ready_fn = lambda: artifacts._sglang_health_ready(ctx, readiness)
    return ctx
