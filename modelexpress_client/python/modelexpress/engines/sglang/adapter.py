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

    def build_identity(self) -> p2p_pb2.SourceIdentity:
        return build_sglang_source_identity(
            model_config=self.model_config,
        )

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
        """Gather rank-local state through SGLang's world CPU process group."""
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return (state,)

        parallel = _get_sglang_parallel_context()
        if parallel is not None:
            group = parallel.world_group
        else:
            from sglang.srt.distributed import parallel_state

            group = parallel_state.get_world_group()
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
        adopt_hidden_tensors(
            result.model,
            self.accelerator_backend,
            exclude=self._exclude_hidden_tensor_object,
        )
        tensors = collect_module_tensors(
            result.model,
            self.accelerator_backend,
            include_host_parameters=self.discovers_host_parameters(),
        )
        if is_sglang_draft_model(self.model_config):
            selector = draft_weight_adapter_for(
                type(result.model).__name__, role="draft", model=result.model
            )
            if selector is not None:
                tensors = selector.publishable(result.model, tensors)
            else:
                prefixes = _target_shared_draft_prefixes(result.model)
                if prefixes:
                    tensors = {
                        name: tensor
                        for name, tensor in tensors.items()
                        if not name.startswith(prefixes)
                    }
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
        if self._model_streamer_distributed_enabled():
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

    def after_weight_iter_load(self, result: LoadResult) -> LoadResult:
        # Release the loader's cached staging memory before post-processing, as
        # SGLang's DefaultModelLoader.load_weights_only does. Otherwise tensors
        # created by process_weights_after_loading can land in those cached
        # segments and keep them reserved, shrinking the KV cache.
        self.accelerator_backend.empty_cache()
        with capture_tensor_attrs(self.accelerator_backend):
            return self._process_weights_after_loading(result)

    def load_via_native(self, result: LoadResult) -> LoadResult:
        if result.model is None:
            raise RuntimeError("SGLang native loading requires result.model")

        from sglang.srt.configs.load_config import LoadFormat
        from sglang.srt.model_loader.loader import DefaultModelLoader

        disk_config = copy.copy(self.load_config)
        disk_config.load_format = LoadFormat.AUTO
        disk_loader = DefaultModelLoader(disk_config)
        weights_iter = disk_loader._get_all_weights(self.model_config, result.model)
        # Same capture as the target path so the source publishes the derived
        # MLA tensors under matching buffer names (symmetric manifest).
        with capture_tensor_attrs(self.accelerator_backend):
            DefaultModelLoader.load_weights_and_postprocess(
                result.model, weights_iter, self.target_device,
            )
        return result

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

    def _process_weights_after_loading(self, result: LoadResult) -> LoadResult:
        if result.model is None:
            raise RuntimeError("SGLang post-load processing requires result.model")

        from sglang.srt.model_loader.loader import device_loading_context

        for _, module in result.model.named_modules():
            quant_method = getattr(module, "quant_method", None)
            if quant_method is not None:
                with device_loading_context(module, self.target_device):
                    quant_method.process_weights_after_loading(module)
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


def _target_shared_draft_prefixes(model) -> tuple[str, ...]:
    """Tensor-name prefixes SGLang swaps for the target's after an MTP draft loads.

    Same-checkpoint drafts (MTP / NextN) go through the EAGLE worker's
    non-EAGLE3 branch, which calls ``set_embed_and_head(embed, head)``: the
    draft's own ``model.embed_tokens.weight`` and ``lm_head.weight`` are
    deleted and replaced with the target's (the embedding only on a single
    pipeline stage, where the target provides it). Those draft copies are
    discarded, so they are neither served nor received over P2P; holding them
    for NIXL would pin memory SGLang frees right after the load.
    """
    if not hasattr(model, "set_embed_and_head"):
        return ()
    prefixes = ["lm_head."]
    if _get_parallel_size("get_pipeline_model_parallel_world_size") == 1:
        prefixes.insert(0, "model.embed_tokens.")
    return tuple(prefixes)


def build_sglang_source_identity(model_config: ModelConfig) -> p2p_pb2.SourceIdentity:
    """Build a ModelExpress SourceIdentity from SGLang model state."""
    try:
        mx_version = pkg_version("modelexpress")
    except Exception:
        mx_version = "0.0.0"

    tensor_parallel_size = _get_parallel_size(
        "get_tensor_model_parallel_world_size"
    )

    return p2p_pb2.SourceIdentity(
        mx_version=mx_version,
        mx_source_type=p2p_pb2.MX_SOURCE_TYPE_WEIGHTS,
        model_name=_get_model_name(model_config),
        backend_framework=p2p_pb2.BACKEND_FRAMEWORK_SGLANG,
        tensor_parallel_size=tensor_parallel_size,
        pipeline_parallel_size=_get_parallel_size(
            "get_pipeline_model_parallel_world_size"
        ),
        expert_parallel_size=_get_parallel_size(
            "get_moe_expert_parallel_world_size"
        ),
        dtype=_get_dtype(model_config),
        quantization=_get_quantization(model_config),
        revision=_get_revision(model_config),
        extra_parameters=_get_layout_parameters(tensor_parallel_size),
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
    override = envs.MX_MODEL_REVISION
    if override:
        return override
    return str(getattr(model_config, "revision", "") or "")


def _get_sglang_parallel_context() -> ParallelContext | None:
    """Use the scoped parallel API when provided by SGLang."""
    try:
        from sglang.srt.runtime_context import get_parallel
    except ModuleNotFoundError as exc:
        if exc.name != "sglang.srt.runtime_context":
            raise
        return None
    return get_parallel()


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


def _get_layout_parameters(tensor_parallel_size: int) -> dict[str, str]:
    """Return SGLang's effective weight-layout parallelism.

    ``tensor_parallel_size`` alone is not sufficient for SGLang models using
    attention context/data parallelism.  In particular, DeepSeek DSA prefill
    CP can make the attention shard size smaller than the ordinary TP size,
    while ``moe_dense_tp_size=1`` replicates dense MLP weights.  These values
    are included in ``extra_parameters`` so they participate in the
    content-addressed source ID.

    SGLang v0.5.16 and later expose the resolved topology through
    ``runtime_context``.  Do not substitute ordinary TP when that state is not
    available: doing so would merge incompatible source pools, which is the
    failure this identity is intended to prevent.
    """

    try:
        from sglang.srt.runtime_context import get_parallel, get_server_args

        parallel = get_parallel()
        server_args = get_server_args()
        attention_tp_size = int(parallel.attn_tp_size)
        attention_cp_size = int(parallel.attn_cp_size)
        attention_dp_size = int(parallel.attn_dp_size)
    except Exception as exc:
        raise RuntimeError(
            "Cannot build a safe SGLang ModelExpress source identity before "
            "the resolved parallel layout is available"
        ) from exc

    # ``moe_dense_tp_size`` is a configuration value, while the layout needs
    # its effective value: None means that dense MLPs use ordinary TP.
    configured_dense_tp = getattr(server_args, "moe_dense_tp_size", None)
    if configured_dense_tp is None:
        dense_mlp_tp_size = tensor_parallel_size
    else:
        dense_mlp_tp_size = int(configured_dense_tp)

    return {
        "attention_tp_size": str(attention_tp_size),
        "attention_cp_size": str(attention_cp_size),
        "attention_dp_size": str(attention_dp_size),
        "dense_mlp_tp_size": str(dense_mlp_tp_size),
    }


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
    ctx = LoadContext(
        model_config=model_config,
        load_config=load_config,
        target_device=adapter.get_target_device(),
        global_rank=global_rank,
        worker_rank=worker_rank,
        local_rank=adapter.get_local_rank(),
        device_id=adapter.get_device_id(),
        identity=adapter.build_identity(),
        mx_client=create_metadata_client(
            worker_rank=worker_rank,
            server_url=server_url,
        ),
        worker_id=uuid.uuid4().hex[:8],
        adapter=adapter,
        accelerator_backend=adapter.accelerator_backend,
    )
    ctx.artifact_ready_fn = lambda: artifacts._sglang_health_ready(ctx, readiness)
    return ctx
